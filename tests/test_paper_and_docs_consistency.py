"""Consistency & hygiene tests for MujoLab-Bench paper, figures, policies, and report."""

from __future__ import annotations

import json
import re
from pathlib import Path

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

    # Track C: 15-trial SysID headline stats
    ts = json.loads((ROOT_DIR / "benchmarks" / "results" / "track_c_sysid_15trials.json").read_text(encoding="utf-8"))
    go2_med_red = ts["summary"]["val_rmse_reduction_pct"]["median"]
    go2_delay_cnt = ts["summary"]["delay_exact_match_count"]
    l7_med_red = ts["secondary_embodiment_robotera_l7"]["summary"]["val_rmse_reduction_pct"]["median"]
    assert f"{go2_med_red:.1f}%" in report_txt
    assert f"{go2_delay_cnt}/15" in report_txt
    assert f"{l7_med_red:.1f}%" in report_txt
