"""Consistency & hygiene tests for MujoLab-Bench paper, figures, policies, and report."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from studio.rl.sim2real import evaluate_sim2real_readiness, export_sim2real_bundle

ROOT_DIR = Path(__file__).resolve().parent.parent

EXPECTED_POLICIES = (
    "l7_kungfu_kick_v1",
    "l7_athletic_jump_v1",
    "l7_shanshenbu_v5",
    "l7_walk_v3",
    "l7_stand_v1",
    "xbot_l_walk_v1",
    "g1_walk_v1",
    "go2_trot_v1",
)

EXPECTED_FIGURES = (
    "fig1_architecture_throughput",
    "fig2_ablation_learning_curves",
    "fig3_friction_payload_heatmaps",
    "fig4_agile_skills_kinematics_push",
    "fig5_cross_embodiment_biomechanics",
    "fig6_sysid_parameter_recovery",
)

BANNED_BUZZWORDS = ("赋能", "闭环", "飞轮", "范式", "护航", "盾牌", "中枢", "引擎")
PRIVATE_PATH_RE = re.compile(r"/Users/|Developer ID Application|TEAM_?ID\s*[:=]\s*[A-Z0-9]{10}")


def test_all_8_policies_present_with_valid_onnx_and_meta() -> None:
    policies_dir = ROOT_DIR / "policies"
    for pid in EXPECTED_POLICIES:
        pdir = policies_dir / pid
        assert pdir.is_dir(), f"Missing policy dir: {pid}"
        onnx_path = pdir / "policy.onnx"
        meta_path = pdir / "policy_meta.json"
        assert onnx_path.is_file() and onnx_path.stat().st_size > 10_000, f"Invalid ONNX: {onnx_path}"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta.get("policy_id") == pid
        assert meta.get("model_id")
        assert int(meta.get("action_dim", 0)) > 0
        assert int(meta.get("obs_dim", 0)) > 0


def test_all_6_publication_figure_pairs_exist() -> None:
    fig_dir = ROOT_DIR / "docs" / "paper" / "figures"
    for stem in EXPECTED_FIGURES:
        pdf_p = fig_dir / f"{stem}.pdf"
        png_p = fig_dir / f"{stem}.png"
        assert pdf_p.is_file() and pdf_p.stat().st_size > 5_000, f"Missing/empty PDF: {pdf_p}"
        assert png_p.is_file() and png_p.stat().st_size > 20_000, f"Missing/empty PNG: {png_p}"
        assert pdf_p.read_bytes()[:4] == b"%PDF"
        assert png_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_paper_and_report_artifacts_privacy_and_buzzword_clean() -> None:
    pdf_path = ROOT_DIR / "docs" / "paper" / "mujolab_bench_paper.pdf"
    tex_path = ROOT_DIR / "docs" / "paper" / "mujolab_bench_paper.tex"
    bib_path = ROOT_DIR / "docs" / "paper" / "references.bib"
    rep_path = ROOT_DIR / "docs" / "BENCHMARK_REPORT.md"

    assert pdf_path.is_file() and pdf_path.stat().st_size > 50_000
    assert pdf_path.read_bytes()[:4] == b"%PDF"

    for text_path in (tex_path, bib_path, rep_path):
        assert text_path.is_file(), f"Missing {text_path}"
        txt = text_path.read_text(encoding="utf-8")
        assert PRIVATE_PATH_RE.search(txt) is None, f"Private path/ID leaked in {text_path}"

    report_txt = rep_path.read_text(encoding="utf-8")
    for word in BANNED_BUZZWORDS:
        assert word not in report_txt, f"Banned buzzword {word!r} found in BENCHMARK_REPORT.md"


def test_benchmark_report_headline_metrics_match_json_sources() -> None:
    report_txt = (ROOT_DIR / "docs" / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")

    # Track A: l7_kungfu_kick_v1 peak foot lifts & l7_shanshenbu_v5 push
    ta = json.loads((ROOT_DIR / "benchmarks" / "results" / "track_a_agile_skills.json").read_text(encoding="utf-8"))
    kick_nom = ta["policies"]["l7_kungfu_kick_v1"]["nominal"]
    assert f"{kick_nom['peak_right_foot_clearance_cm']:.2f} cm" in report_txt
    assert f"{kick_nom['peak_left_foot_clearance_cm']:.2f} cm" in report_txt
    shan_push = ta["policies"]["l7_shanshenbu_v5"]["push_envelope"]["mean_max_force_n"]
    assert f"{shan_push:.1f} N" in report_txt

    # Track B: cross-embodiment Go2 FPS & specific impulse
    tb = json.loads((ROOT_DIR / "benchmarks" / "results" / "track_b_cross_embodiment.json").read_text(encoding="utf-8"))
    go2_fps = tb["embodiments"]["unitree_go2"]["mjx_training"]["mean_steps_per_sec"]
    assert f"{round(go2_fps):,}" in report_txt
    go2_imp = tb["embodiments"]["unitree_go2"]["specific_push_tolerance_8dir"]["mean_j_max_per_kg"]
    assert f"{go2_imp:.3f}" in report_txt
    l7_cot = tb["embodiments"]["robotera_l7"]["energetics"]["cot_total"]
    assert f"{l7_cot:.3f}" in report_txt

    # Track C: 12-run contact ablation headline stats
    tc = json.loads((ROOT_DIR / "benchmarks" / "results" / "track_c_contact_ablation_12runs.json").read_text(encoding="utf-8"))
    c0_slip = tc["aggregated_by_condition"]["C0_condim3_baseline"]["nominal_1cycle"]["stance_slip_mm_s"]["mean"]
    c2_slip = tc["aggregated_by_condition"]["C2_condim4_4corner_nodr"]["nominal_1cycle"]["stance_slip_mm_s"]["mean"]
    c3_grid = tc["aggregated_by_condition"]["C3_full_mujolab_dr"]["grid_overall_survival_pct"]["mean"]
    c2_delta = tc["relative_improvement_vs_c0"]["C2_condim4_4corner_nodr"]["nom1_stance_slip_mm_s_delta_pct"]
    assert f"{c0_slip:.2f}" in report_txt
    assert f"{c2_slip:.2f}" in report_txt
    assert f"{c3_grid:.2f}" in report_txt
    assert f"{c2_delta:.2f}%" in report_txt

    # Track C: 15-trial SysID headline stats (all 3 regimes)
    ts = json.loads((ROOT_DIR / "benchmarks" / "results" / "track_c_sysid_15trials.json").read_text(encoding="utf-8"))
    go2_med_red = ts["summary"]["val_rmse_reduction_pct"]["median"]
    go2_delay_cnt = ts["summary"]["delay_exact_match_count"]
    l7_med_red = ts["secondary_embodiment_robotera_l7"]["summary"]["val_rmse_reduction_pct"]["median"]
    pd_block = ts["robotera_l7_closed_loop_pd"]
    pd_med_red = pd_block["summary"]["val_rmse_reduction_pct"]["median"]
    pd_delay_cnt = pd_block["summary"]["delay_exact_match_count"]
    assert f"{go2_med_red:.1f}%" in report_txt
    assert f"{go2_delay_cnt}/15" in report_txt
    assert f"{l7_med_red:.1f}%" in report_txt
    assert f"{pd_med_red:.1f}%" in report_txt
    assert f"{pd_delay_cnt}/15" in report_txt

    # Verify SysID mean wall times match serialized JSON across BOTH report and LaTeX manuscript
    tex_txt = (ROOT_DIR / "docs" / "paper" / "mujolab_bench_paper.tex").read_text(encoding="utf-8")
    go2_rt = ts["summary"]["runtime_sec"]["mean"]
    l7_rt = ts["secondary_embodiment_robotera_l7"]["summary"]["runtime_sec"]["mean"]
    pd_rt = pd_block["summary"]["runtime_sec"]["mean"]
    for rt in (go2_rt, l7_rt, pd_rt):
        assert f"`{rt:.2f} s`" in report_txt
        assert f"${rt:.2f}$" in tex_txt
    assert r"mjx\_training.mean\_steps\_per\_sec" in tex_txt
    assert r"mjx\_throughput.mean\_steps\_per\_sec" not in tex_txt


def test_strict_rfc8259_json_no_nan_or_infinity() -> None:
    def _reject_const(tok: str) -> None:
        raise ValueError(f"Non-RFC-8259 JSON constant: {tok}")

    targets = sorted((ROOT_DIR / "policies").glob("*/*.json")) + sorted(
        (ROOT_DIR / "benchmarks" / "results").glob("*.json")
    )
    assert len(targets) >= 20
    for path in targets:
        json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)


def test_version_synchronized_to_2_2_0() -> None:
    ver = (ROOT_DIR / "VERSION").read_text(encoding="utf-8").strip()
    assert ver == "2.2.0"
    pyproject = (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{ver}"' in pyproject
    pkg = json.loads((ROOT_DIR / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert pkg["version"] == ver
    assert f"## [{ver}]" in (ROOT_DIR / "CHANGELOG.md").read_text(encoding="utf-8")


def test_g1_vector_action_scale_readiness_and_sdk_self_tests(tmp_path: Path) -> None:
    # G1 must pass Gate 7 preserving its 12-element per-joint action_scale (0.06 ankles)
    rep_g1 = evaluate_sim2real_readiness("g1_walk_v1")
    assert rep_g1["verdict"] == "conditional"
    assert rep_g1["ready"] is True
    assert rep_g1["summary"]["pass_count"] == 6
    assert rep_g1["summary"]["warn_count"] == 1
    assert rep_g1["summary"]["fail_count"] == 0
    g1_scale = rep_g1["contract"]["action_scale"]
    assert isinstance(g1_scale, list) and len(g1_scale) == 12
    assert g1_scale[4] == 0.06 and g1_scale[5] == 0.06

    # Export and execute sim2real_runner.py --self-test on both SDK targets
    for pid, sdk in (("g1_walk_v1", "unitree_sdk2"), ("l7_kungfu_kick_v1", "robotera_sdk")):
        exp = export_sim2real_bundle(pid, target_sdk=sdk, exports_dir=tmp_path)
        zip_path = Path(exp["path"])
        extract_dir = tmp_path / f"{pid}_{sdk}"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        manifest = json.loads((extract_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
        if pid == "g1_walk_v1":
            m_scale = manifest["contract"]["action_scale"]
            assert isinstance(m_scale, list) and m_scale[4] == 0.06 and m_scale[5] == 0.06
        proc = subprocess.run(
            [sys.executable, str(extract_dir / "sim2real_runner.py"), "--self-test"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"{pid}/{sdk} --self-test failed:\n{proc.stdout}\n{proc.stderr}"


def test_all_four_exported_sdk_bridges_read_state_and_safety_guard(tmp_path: Path) -> None:
    """Verify RobotState schema and monotonic clock compatibility across all 4 SDK bridges."""
    import importlib.util
    import time
    from types import SimpleNamespace

    for sdk in ("generic_onnx", "robotera_sdk", "unitree_sdk2", "ros2_control"):
        exp = export_sim2real_bundle("g1_walk_v1", target_sdk=sdk, exports_dir=tmp_path)
        extract_dir = tmp_path / f"bridge_check_{sdk}"
        with zipfile.ZipFile(exp["path"], "r") as zf:
            zf.extractall(extract_dir)
        manifest = json.loads((extract_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
        spec = importlib.util.spec_from_file_location(
            f"sim2real_runner_{sdk}",
            extract_dir / "sim2real_runner.py",
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        guard = mod.SafetyGuard(manifest)
        n = int(manifest["contract"]["action_dim"])

        if sdk == "generic_onnx":
            bridge = mod.GenericOnnxBridge(manifest)
            bridge.connect()
            st = bridge.read_state()
        elif sdk == "robotera_sdk":
            bridge = mod.RoboteraSDKBridge(manifest)
            bridge._connected = True
            pkt = json.dumps(
                {
                    "q": [0.0] * n,
                    "dq": [0.0] * n,
                    "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "omega_body": [0.01, -0.02, 0.03],
                    "timestamp": 1700000000.0,
                }
            ).encode("utf-8")
            bridge._sock = SimpleNamespace(sendall=lambda _b: None, recv=lambda _n: pkt, close=lambda: None)
            st = bridge.read_state()
        elif sdk == "unitree_sdk2":
            bridge = mod.UnitreeSDK2DDSBridge(manifest)
            st_none = bridge.read_state()
            cmd_none = guard.filter(manifest["pd_gains"]["default_dof_pos"], st_none, time.monotonic())
            assert not cmd_none.emergency_damping
            bridge._latest_msg = SimpleNamespace(
                motor_state=[SimpleNamespace(q=0.0, dq=0.0) for _ in range(n)],
                imu_state=SimpleNamespace(quaternion=[1.0, 0.0, 0.0, 0.0], gyroscope=[0.0, 0.0, 0.0]),
            )
            st = bridge.read_state()
        else:
            bridge = mod.ROS2ControlBridge(manifest)
            st = bridge.read_state()

        assert st.q.shape == (n,)
        assert st.dq.shape == (n,)
        assert st.gyro.shape == (3,)
        assert st.projected_gravity.shape == (3,)
        assert abs(float(st.projected_gravity[2]) + 1.0) < 1e-5
        cmd = guard.filter([0.0] * n, st, time.monotonic())
        assert not cmd.emergency_damping, f"{sdk} unexpectedly triggered watchdog/emergency: {cmd.reason}"
