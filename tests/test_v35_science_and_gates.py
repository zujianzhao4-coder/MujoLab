"""Verification tests for MujoLab v3.5 scientific primitives & honest safety gates.

Covers:
1. Honest 4-state Sim2Real safety gates (blocking NOT_READY / fell stress scenarios,
   incomplete when evals missing, conditional vs ready, clean human-readable display fields,
   and MuJoCo version physics_fingerprint in deploy_manifest.json).
2. Diagnostic filmstrip capture (real PNG + optional <=768px JPEG base64, zero live mutation).
3. Ranked per-joint torque & limit-margin diagnostics.
4. Isolated 2D Domain Randomization grid & 8-direction polar push recovery sweeps.
5. Menagerie-grade MJCF asset auditor (zero rest self-contacts on XHand right + traversal guard).
6. Community 3-second Sim2Sim contract auditor (Zero-Action hold probe + joint-order alignment).
7. Curriculum Lab 03 IK error curve unit/axis bugfix (no cm stuffed into tilt_deg).
8. Unified RL deployment bundle export & multi-run RewardConfig/metric comparison.
"""

from __future__ import annotations

import base64
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from studio.rl.manager import RLTrainingManager
from studio.rl.sim2real import evaluate_sim2real_readiness, export_sim2real_bundle
from studio.sim.curriculum import run_ab_experiment
from studio.sim.engine import SimStudio
from studio.sim.sweep import (
    audit_mjcf_asset,
    audit_sim2sim_contract,
    capture_sim_filmstrip,
    get_joint_diagnostics,
    run_dr_robustness_sweep,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
_RAW_SNAKE_EQ_RE = re.compile(r"[a-z]+_[a-z]+\s*=")


def _assert_clean_gate_displays(report: dict) -> None:
    for gate in report["gates"]:
        md = gate.get("measured_display")
        td = gate.get("threshold_display")
        assert isinstance(md, str) and len(md) > 0, f"missing measured_display on {gate['id']}"
        assert isinstance(td, str) and len(td) > 0, f"missing threshold_display on {gate['id']}"
        assert _RAW_SNAKE_EQ_RE.search(md) is None, f"raw snake_case dump in measured_display: {md!r}"
        assert _RAW_SNAKE_EQ_RE.search(td) is None, f"raw snake_case dump in threshold_display: {td!r}"
        assert gate.get("fix_action") in (None, "run_eval", "run_stress")


# ----------------------------------------------------------------------
# 1. Honest Sim2Real 4-State Safety Gates & Physics Fingerprint
# ----------------------------------------------------------------------


def test_sim2real_blocks_not_ready_and_fell_stress_scenarios(tmp_path: Path) -> None:
    # Real policy l7_athletic_jump_v1: stress_test.json has verdict=NOT_READY and +8 kg payload fell at 3.34s
    jump = evaluate_sim2real_readiness("l7_athletic_jump_v1")
    jump_gates = {g["id"]: g for g in jump["gates"]}
    assert jump_gates["disturbance_robustness"]["status"] == "fail"
    assert jump_gates["disturbance_robustness"]["fix_action"] == "run_stress"
    assert len(jump_gates["disturbance_robustness"]["measured"]["fallen_scenarios"]) >= 1
    assert jump["verdict"] == "blocked"
    assert jump["ready"] is False
    _assert_clean_gate_displays(jump)

    # Real policy l7_walk_v3: both evals exist, 5/5 stress upright -> ready & ready=True
    walk = evaluate_sim2real_readiness("l7_walk_v3")
    walk_gates = {g["id"]: g for g in walk["gates"]}
    assert walk_gates["disturbance_robustness"]["status"] == "pass"
    assert walk["verdict"] == "ready"
    assert walk["ready"] is True
    _assert_clean_gate_displays(walk)

    # Installed policy xbot_l_walk_v1: missing sim2sim_eval.json & stress_test.json -> incomplete & ready=False
    xbot = evaluate_sim2real_readiness("xbot_l_walk_v1")
    xbot_gates = {g["id"]: g for g in xbot["gates"]}
    assert xbot["verdict"] == "incomplete"
    assert xbot["ready"] is False
    assert xbot_gates["upright_stability"]["fix_action"] == "run_eval"
    assert xbot_gates["disturbance_robustness"]["fix_action"] == "run_stress"
    _assert_clean_gate_displays(xbot)

    # Synthetic policy: explicit fell=True on one scenario must FAIL Gate 6 even if 4/5 passed & verdict != NOT_READY
    src_dir = ROOT_DIR / "policies" / "l7_walk_v3"
    syn_dir = tmp_path / "syn_fell_stress"
    syn_dir.mkdir()
    (syn_dir / "policy.onnx").write_bytes((src_dir / "policy.onnx").read_bytes())
    (syn_dir / "policy_meta.json").write_text((src_dir / "policy_meta.json").read_text(encoding="utf-8"), encoding="utf-8")
    (syn_dir / "sim2sim_eval.json").write_text(
        json.dumps(
            {
                "policy_id": "syn_fell_stress",
                "cmd_vel": {"vx": 0.4, "vy": 0.0, "yaw_rate": 0.0},
                "unperturbed": {
                    "survived_sec": 5.0,
                    "target_sec": 5.0,
                    "survived_full": True,
                    "fell": False,
                    "max_tilt_deg": 3.0,
                    "mean_tilt_deg": 1.2,
                    "mean_vel_err_mps": 0.08,
                    "mean_torque_rms_nm": 24.0,
                },
                "max_survived_push_n": 120.0,
            }
        ),
        encoding="utf-8",
    )
    (syn_dir / "stress_test.json").write_text(
        json.dumps(
            {
                "passed_count": 4,
                "total_count": 5,
                "verdict": "CONDITIONAL",
                "scenarios": [
                    {"id": "nominal", "label": "标称稳态", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 3.0},
                    {"id": "lateral_push", "label": "强侧推", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 5.0},
                    {"id": "low_friction", "label": "低摩擦", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 4.0},
                    {"id": "payload_8kg", "label": "负重", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 4.5},
                    {"id": "latency_noise", "label": "延迟噪声", "passed": False, "fell": True, "survived_s": 2.56, "target_s": 4.0, "max_tilt_deg": 68.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    syn_rep = evaluate_sim2real_readiness(
        "syn_fell_stress",
        rl_outputs_dir=tmp_path,
        policies_dir=tmp_path / "empty_pols",
    )
    syn_gates = {g["id"]: g for g in syn_rep["gates"]}
    assert syn_gates["disturbance_robustness"]["status"] == "fail"
    assert syn_rep["verdict"] == "blocked"
    assert syn_rep["ready"] is False
    _assert_clean_gate_displays(syn_rep)

    # Fix stress test to 5/5 clean -> verdict="ready", ready=True
    (syn_dir / "stress_test.json").write_text(
        json.dumps(
            {
                "passed_count": 5,
                "total_count": 5,
                "verdict": "READY",
                "scenarios": [
                    {"id": "nominal", "label": "标称稳态", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 3.0},
                    {"id": "lateral_push", "label": "强侧推", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 5.0},
                    {"id": "low_friction", "label": "低摩擦", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 4.0},
                    {"id": "payload_8kg", "label": "负重", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 4.5},
                    {"id": "latency_noise", "label": "延迟噪声", "passed": True, "fell": False, "survived_s": 4.0, "target_s": 4.0, "max_tilt_deg": 6.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    ready_rep = evaluate_sim2real_readiness(
        "syn_fell_stress",
        rl_outputs_dir=tmp_path,
        policies_dir=tmp_path / "empty_pols",
    )
    assert ready_rep["verdict"] == "ready"
    assert ready_rep["ready"] is True
    assert ready_rep["summary"]["fail_count"] == 0
    assert ready_rep["summary"]["warn_count"] == 0

    # Export manifest must include mujoco_version inside physics_fingerprint
    exp = export_sim2real_bundle("l7_walk_v3", target_sdk="generic_onnx", exports_dir=tmp_path)
    with zipfile.ZipFile(exp["path"], "r") as zf:
        manifest = json.loads(zf.read("deploy_manifest.json").decode("utf-8"))
    assert "physics_fingerprint" in manifest
    assert manifest["physics_fingerprint"]["mujoco_version"] not in ("", "unknown", "unavailable")
    assert manifest["readiness_gate"]["verdict"] == "ready"


# ----------------------------------------------------------------------
# 2. Filmstrip Capture & Per-Joint Diagnostics
# ----------------------------------------------------------------------


def test_capture_sim_filmstrip_and_joint_diagnostics(tmp_path: Path) -> None:
    studio = SimStudio(model_id="robotera_l7", control_mode="pd_servo")
    try:
        studio.advance(0.1)
        steps_before = studio.steps

        # 1) Filmstrip PNG + optional downscaled base64 JPEG (zero live mutation)
        res = capture_sim_filmstrip(
            studio,
            views=("front", "side"),
            num_frames=3,
            duration_s=0.4,
            exports_dir=tmp_path,
            include_base64=True,
        )
        assert studio.steps == steps_before, "capture_sim_filmstrip must not mutate live studio"
        assert res["ok"] is True
        assert res["filename"].startswith("filmstrip_robotera_l7_")
        assert res["filename"].endswith(".png")
        assert res["url"] == f"/api/exports/{res['filename']}"

        png_path = Path(res["path"])
        assert png_path.is_file()
        raw_png = png_path.read_bytes()
        assert len(raw_png) > 5000
        assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
        assert res["width"] == 320 * 3
        assert res["height"] > 240 * 2
        assert isinstance(res["failure_tags"], list) and len(res["failure_tags"]) >= 1
        assert "upright_ok" in res["failure_tags"]
        assert len(res["frame_metrics"]) == 3

        assert "image_b64" in res and len(res["image_b64"]) > 500
        thumb = Image.open(io.BytesIO(base64.b64decode(res["image_b64"])))
        assert max(thumb.width, thumb.height) <= 768

        # 2) Per-joint diagnostics
        diag = get_joint_diagnostics(studio, top_k=8)
        assert diag["ok"] is True
        assert diag["model_id"] == "robotera_l7"
        assert 1 <= len(diag["joints"]) <= 8
        assert diag["total_joints"] >= 20
        for row in diag["joints"]:
            for k in (
                "name",
                "qpos",
                "qvel",
                "torque_nm",
                "torque_limit_nm",
                "torque_sat_pct",
                "range",
                "limit_margin_rad",
                "at_limit",
            ):
                assert k in row
        assert isinstance(diag["com_margin_cm"], float)
        assert isinstance(diag["foot_slip_mps"], float)
        assert isinstance(diag["self_collision_count"], int)
        assert diag["peak_torque_joint"] is not None
        assert diag["worst_limit_joint"] is not None
    finally:
        studio.close()


# ----------------------------------------------------------------------
# 3. Domain Randomization Grid & Polar Push Sweeps
# ----------------------------------------------------------------------


def test_dr_robustness_sweep_grid_and_polar_push() -> None:
    # Fast 2x2 grid sweep
    grid = run_dr_robustness_sweep(
        "robotera_l7",
        mode="grid",
        axis_x="friction_mu",
        axis_y="push_force_n",
        values_x=[0.15, 0.90],
        values_y=[40.0, 120.0],
        duration_s=0.45,
        seeds=1,
    )
    assert grid["ok"] is True
    assert grid["mode"] == "grid"
    assert grid["values_x"] == [0.15, 0.9]
    assert grid["values_y"] == [40.0, 120.0]
    assert len(grid["matrix"]) == 2
    assert len(grid["matrix"][0]) == 2
    assert 0.0 <= grid["pass_rate"] <= 1.0
    assert grid["failure_boundary_summary"]
    for row in grid["matrix"]:
        for cell in row:
            for k in ("survived", "max_tilt_deg", "peak_torque_nm", "final_z", "score"):
                assert k in cell

    # Fast 8-direction polar push envelope
    polar = run_dr_robustness_sweep(
        "robotera_l7",
        mode="polar_push",
        values_x=[40.0, 100.0],
        duration_s=0.4,
        seeds=1,
    )
    assert polar["ok"] is True
    assert polar["mode"] == "polar_push"
    assert len(polar["directions"]) == 8
    angles = [d["angle_deg"] for d in polar["directions"]]
    assert angles == [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    assert polar["weakest_direction_deg"] in angles
    assert polar["mean_max_force_n"] >= 0.0


# ----------------------------------------------------------------------
# 4. Menagerie-Grade MJCF Auditor & Sim2Sim Contract Auditor
# ----------------------------------------------------------------------


def test_audit_mjcf_asset_and_sim2sim_contract(tmp_path: Path) -> None:
    # XHand right clean MJCF must have 0 rest self-contacts & Grade A
    hand_audit = audit_mjcf_asset("robotera_xhand_right")
    assert hand_audit["ok"] is True
    assert hand_audit["model_id"] == "robotera_xhand_right"
    assert hand_audit["rest_self_contact_count"] == 0
    assert hand_audit["rest_self_contacts"] == []
    assert hand_audit["suggested_excludes_xml"] == ""
    assert hand_audit["score"] >= 85.0
    assert hand_audit["grade"] == "A"
    assert len(hand_audit["checks"]) == 5

    # Traversal attempts must be rejected
    for bad in ("../etc/passwd", "/etc/passwd", "models/../../etc/hosts"):
        with pytest.raises(ValueError):
            audit_mjcf_asset(bad)

    # Sim2Sim contract audit on l7_walk_v3 must pass zero-action + joint-order alignment
    c_audit = audit_sim2sim_contract("l7_walk_v3")
    assert c_audit["ok"] is True
    assert c_audit["passed"] is True
    chk_map = {c["id"]: c for c in c_audit["checks"]}
    assert chk_map["joint_order_alignment"]["status"] == "pass"
    assert chk_map["obs_action_contract"]["status"] == "pass"
    assert chk_map["zero_action_hold_probe"]["status"] == "pass"
    assert len(c_audit["policy_to_mujoco_indices"]) == 12
    assert c_audit["zero_action_probe"]["all_finite"] is True
    assert c_audit["physics_fingerprint"]["mujoco_version"] not in ("", "unknown")

    # Broken buzzing PD gains must trip zero_action_hold_probe
    src_dir = ROOT_DIR / "policies" / "l7_walk_v3"
    bad_dir = tmp_path / "l7_buzz_bad"
    bad_dir.mkdir()
    (bad_dir / "policy.onnx").write_bytes((src_dir / "policy.onnx").read_bytes())
    bad_meta = json.loads((src_dir / "policy_meta.json").read_text(encoding="utf-8"))
    bad_meta["policy_id"] = "l7_buzz_bad"
    bad_meta["kps"] = [v * 4.0 for v in bad_meta["kps"]]
    bad_meta["kds"] = [v * 0.005 for v in bad_meta["kds"]]
    (bad_dir / "policy_meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")

    bad_audit = audit_sim2sim_contract(
        "l7_buzz_bad",
        rl_outputs_dir=tmp_path,
        policies_dir=tmp_path / "empty_pols",
    )
    bad_chks = {c["id"]: c for c in bad_audit["checks"]}
    assert bad_chks["zero_action_hold_probe"]["status"] == "fail"
    assert bad_audit["passed"] is False


# ----------------------------------------------------------------------
# 5. Lab 03 IK Mislabeling Bugfix
# ----------------------------------------------------------------------


def test_curriculum_lab03_emits_real_ik_error_cm_without_mislabeling_tilt() -> None:
    res = run_ab_experiment(module_id="lab_wholebody_ik", experiment_id="ik_reach_vs_singular")
    assert res["ok"] is True
    assert res["primary_metric"] == "final_ik_error_cm"
    assert res["primary_metric_key"] == "ik_error_cm"
    assert res["primary_metric_label"] == "IK 末端误差"
    assert res["primary_metric_unit"] == "cm"

    curves_a = res["variant_a"]["curves"]
    curves_b = res["variant_b"]["curves"]
    assert "ik_error_cm" in curves_a and "ik_error_cm" in curves_b
    assert "tilt_deg" in curves_a and "tilt_deg" in curves_b
    assert "com_shift_cm" in curves_a and "com_shift_cm" in curves_b

    # Singular reach (variant_b) must have noticeably larger IK error (cm) while standing_hold tilt stays near 0 deg
    assert max(curves_b["ik_error_cm"]) > max(curves_a["ik_error_cm"])
    assert max(curves_b["ik_error_cm"]) > 0.5
    assert res["metrics_b"]["final_ik_error_cm"] == pytest.approx(curves_b["ik_error_cm"][-1], abs=1e-4)
    assert res["metrics_b"]["max_tilt_deg"] == pytest.approx(max(curves_b["tilt_deg"]), abs=1e-4)
    assert curves_b["tilt_deg"] != curves_b["ik_error_cm"]
    assert max(curves_b["tilt_deg"]) < 2.0
    assert curves_b["torque_nm"] != curves_b["com_shift_cm"]


# ----------------------------------------------------------------------
# 6. Unified RL Export & Multi-Run Comparison
# ----------------------------------------------------------------------


def test_unified_rl_export_and_compare_runs(tmp_path: Path) -> None:
    mgr = RLTrainingManager(root_dir=ROOT_DIR)

    # Unified export routes through sim2real.export_sim2real_bundle & runs cleanly via --self-test
    fname, zbytes = mgr.export_deploy_bundle("l7_walk_v3")
    assert fname == "l7_walk_v3_deploy_bundle.zip"
    extract_dir = tmp_path / "unified_bundle"
    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "policy.onnx",
            "policy_meta.json",
            "deploy_manifest.json",
            "joint_mapping.yaml",
            "sim2real_runner.py",
            "VERIFICATION_REPORT.md",
            "deploy_example.py",
            "README.md",
        }.issubset(names)
        deploy_src = zf.read("deploy_example.py").decode("utf-8")
        assert "Zero-padded fallback" not in deploy_src
        manifest = json.loads(zf.read("deploy_manifest.json").decode("utf-8"))
        assert "mujoco_version" in manifest["physics_fingerprint"]
        zf.extractall(extract_dir)

    proc = subprocess.run(
        [sys.executable, str(extract_dir / "deploy_example.py"), "--self-test"],
        cwd=str(extract_dir),
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    assert proc.returncode == 0, f"deploy_example.py --self-test failed:\n{proc.stdout}\n{proc.stderr}"
    out = json.loads(proc.stdout)
    assert out["ok"] is True
    assert out["watchdog_verified"] is True

    # compare_runs computes RewardConfig diffs + side-by-side metrics
    cmp_res = mgr.compare_runs(["l7_shanshenbu_v5", "l7_athletic_jump_v1"])
    assert cmp_res["ok"] is True
    assert cmp_res["count"] == 2
    assert cmp_res["run_ids"] == ["l7_shanshenbu_v5", "l7_athletic_jump_v1"]
    assert len(cmp_res["changed_weights"]) >= 1
    assert set(cmp_res["metric_comparison"]["sim2real_verdict"].keys()) == {"l7_shanshenbu_v5", "l7_athletic_jump_v1"}
    assert cmp_res["metric_comparison"]["sim2real_verdict"]["l7_shanshenbu_v5"] == "ready"
    assert cmp_res["metric_comparison"]["sim2real_verdict"]["l7_athletic_jump_v1"] == "blocked"
    assert cmp_res["best_run_id"] in ("l7_shanshenbu_v5", "l7_athletic_jump_v1")

    with pytest.raises(ValueError):
        mgr.compare_runs(["l7_walk_v3"])
