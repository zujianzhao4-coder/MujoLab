"""Tests for v3.5 Agent2Sim 31 unified tools (12 SIM_TOOLS + 19 RESEARCH_TOOLS),
LeRobot dataset tools, multimodal MCP image blocks, CLI-mode rich_card/state_sync/workspace_context
parity, offline assistant research & dataset dispatch, and plain-language engineering copy hygiene.
"""

from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studio.agent.cli_bridge import (
    CLI_AGENT_REGISTRY,
    CLIAgentProvider,
    CLIAgentRegistry,
    ClaudeCodeCLIProvider,
    GeminiCLIProvider,
    _format_prompt_with_history,
    format_workspace_context,
)
from studio.agent.mcp_server import handle_jsonrpc_message
from studio.agent.research_tools import (
    RESEARCH_TOOLS,
    ResearchAgentExecutor,
    get_all_tools,
    get_mcp_tools,
)
from studio.api.server import create_app
from studio.api.state import AppState
from studio.nl.controller import NLController
from studio.rl.sim2real import evaluate_sim2real_readiness


def _make_fake_sweep_module() -> types.ModuleType:
    mod = types.ModuleType("studio.sim.sweep")

    def capture_sim_filmstrip(
        studio: Any,
        *,
        exports_dir: Path | None = None,
        views: list[str] | None = None,
        num_frames: int = 4,
        duration_s: float = 1.5,
        include_base64: bool = True,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": True,
            "model_id": getattr(studio, "model_id", "robotera_l7"),
            "views": views or ["hero", "side"],
            "num_frames": num_frames,
            "duration_s": duration_s,
            "url": "/api/exports/filmstrip_test.jpg",
            "path": str((exports_dir or Path(".")) / "filmstrip_test.jpg"),
            "image_mime": "image/jpeg",
        }
        if include_base64:
            out["image_b64"] = "dGVzdC1qcGVnLWJ5dGVz"
        return out

    def get_joint_diagnostics(studio: Any, *, top_k: int = 10) -> dict[str, Any]:
        return {
            "ok": True,
            "model_id": getattr(studio, "model_id", "robotera_l7"),
            "top_k": top_k,
            "joints": [
                {"name": "left_knee_joint", "torque_nm": 42.5, "utilization_pct": 35.4, "limit_margin_rad": 0.48}
            ],
        }

    def run_dr_robustness_sweep(
        *,
        model_id: str = "robotera_l7",
        mode: str = "grid",
        axis_x: str | None = None,
        axis_y: str | None = None,
        duration_s: float = 1.5,
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "model_id": model_id,
            "mode": mode,
            "axis_x": axis_x or "friction_mu",
            "axis_y": axis_y or "push_force_n",
            "duration_s": duration_s,
            "survival_rate_pct": 83.3,
            "grid": [{"x": 0.3, "y": 50.0, "survived": True}],
            "summary": f"{model_id} ({mode}) 存活率 83.3%",
        }

    def audit_mjcf_asset(model_id_or_path: str) -> dict[str, Any]:
        return {
            "ok": True,
            "target": model_id_or_path,
            "score": 94.0,
            "verdict": "HEALTHY",
            "issues": [],
            "summary": f"{model_id_or_path} 静力学与关节执行器映射正常。",
        }

    def audit_sim2sim_contract(
        run_id: str,
        *,
        rl_outputs_dir: Path | None = None,
        policies_dir: Path | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "run_id": run_id,
            "aligned": True,
            "verdict": "ALIGNED",
            "summary": f"{run_id} 观测/动作/PD 契约与 MJCF 完全对齐。",
        }

    mod.capture_sim_filmstrip = capture_sim_filmstrip  # type: ignore[attr-defined]
    mod.get_joint_diagnostics = get_joint_diagnostics  # type: ignore[attr-defined]
    mod.run_dr_robustness_sweep = run_dr_robustness_sweep  # type: ignore[attr-defined]
    mod.audit_mjcf_asset = audit_mjcf_asset  # type: ignore[attr-defined]
    mod.audit_sim2sim_contract = audit_sim2sim_contract  # type: ignore[attr-defined]
    return mod


def _make_fake_lerobot_module() -> types.ModuleType:
    mod = types.ModuleType("studio.core.lerobot_export")

    def load_motion_arrays(motion_id: str, motions_dir: Path | None = None) -> dict[str, Any]:
        return {
            "motion_id": motion_id,
            "model_id": "robotera_l7",
            "qpos": [[0.0] * 12 for _ in range(30)],
            "qvel": [[0.0] * 12 for _ in range(30)],
            "ctrl": [[0.0] * 12 for _ in range(30)],
            "timestamps": [i / 30.0 for i in range(30)],
            "fps": 30.0,
            "joint_names": [f"j_{i}" for i in range(12)],
        }

    def check_trajectory_quality(
        qpos: Any,
        *,
        qvel: Any = None,
        timestamps: Any = None,
        fps: float = 30.0,
        joint_names: list[str] | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        _ = (qvel, timestamps, joint_names, model_id)
        return {
            "score": 92.5,
            "grade": "A",
            "passed": True,
            "metrics": {
                "num_frames": len(qpos),
                "fps": fps,
                "finite_ratio": 1.0,
                "max_joint_vel_rad_s": 1.4,
                "foot_skating_mm_s": 8.2,
            },
            "issues": [],
        }

    def export_lerobot_dataset(
        *,
        exports_dir: Path | None = None,
        motions_dir: Path | None = None,
        motion_id: str | None = None,
        action_id: str | None = None,
        duration_sec: float | None = None,
        fps: float | None = None,
        format_version: str = "v2.1",
        dataset_name: str | None = None,
        studio: Any = None,
    ) -> dict[str, Any]:
        _ = (motions_dir, studio)
        out_root = Path(exports_dir) if exports_dir is not None else Path(".")
        out_root.mkdir(parents=True, exist_ok=True)
        stem = dataset_name or motion_id or action_id or "sim_episode"
        fname = f"lerobot_{stem}_{format_version.replace('.', '_')}.zip"
        out_path = out_root / fname
        out_path.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        return {
            "ok": True,
            "filename": fname,
            "path": str(out_path),
            "download_url": f"/api/exports/{fname}",
            "format_version": format_version,
            "motion_id": motion_id,
            "action_id": action_id,
            "duration_sec": duration_sec or 2.5,
            "fps": fps or 30.0,
            "num_episodes": 1,
            "num_frames": 60,
            "size_bytes": out_path.stat().st_size,
        }

    mod.load_motion_arrays = load_motion_arrays  # type: ignore[attr-defined]
    mod.check_trajectory_quality = check_trajectory_quality  # type: ignore[attr-defined]
    mod.export_lerobot_dataset = export_lerobot_dataset  # type: ignore[attr-defined]
    return mod


# ----------------------------------------------------------------------
# 1. Unified Tool Registry (31 tools) & New Scientific + Dataset Executors
# ----------------------------------------------------------------------


def test_unified_tool_registry_exposes_28_plus_tools() -> None:
    all_tools = get_all_tools()
    mcp_tools = get_mcp_tools()
    names = {t["function"]["name"] for t in all_tools}
    mcp_names = {t["name"] for t in mcp_tools}

    assert len(all_tools) == 42
    assert len(RESEARCH_TOOLS) == 30
    assert names == mcp_names

    required_new = {
        "capture_sim_filmstrip",
        "get_joint_diagnostics",
        "run_policy_stress_suite",
        "run_dr_robustness_sweep",
        "audit_mjcf_asset",
        "audit_sim2sim_contract",
        "compare_rl_runs",
        "install_rl_policy",
        "check_trajectory_quality",
        "export_lerobot_dataset",
    }
    assert required_new.issubset(names)

    # Enriched start_rl_training schema
    start_schema = next(t for t in RESEARCH_TOOLS if t["function"]["name"] == "start_rl_training")
    props = start_schema["function"]["parameters"]["properties"]
    assert {"ref_npz", "gpu", "keep_session"}.issubset(set(props.keys()))

    # New LeRobot dataset schemas
    qual_schema = next(t for t in RESEARCH_TOOLS if t["function"]["name"] == "check_trajectory_quality")
    assert qual_schema["function"]["parameters"]["required"] == ["motion_id"]
    exp_schema = next(t for t in RESEARCH_TOOLS if t["function"]["name"] == "export_lerobot_dataset")
    exp_props = exp_schema["function"]["parameters"]["properties"]
    assert {"motion_id", "action_id", "duration_sec", "fps", "format_version", "dataset_name"}.issubset(set(exp_props.keys()))
    assert exp_props["format_version"]["enum"] == ["v2.1", "v3.0"]


def test_new_research_executors_and_stress_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "studio.sim.sweep", _make_fake_sweep_module())
    monkeypatch.setitem(sys.modules, "studio.core.lerobot_export", _make_fake_lerobot_module())

    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
        policies_dir=tmp_path / "policies",
    )
    try:
        executor = ResearchAgentExecutor(st)

        # 1. capture_sim_filmstrip
        film = executor.execute("capture_sim_filmstrip", {"views": ["hero", "side"], "num_frames": 4, "duration_s": 1.0})
        assert film["ok"] is True
        assert film["views"] == ["hero", "side"]
        assert film["image_b64"] == "dGVzdC1qcGVnLWJ5dGVz"

        # 2. get_joint_diagnostics
        jdiag = executor.execute("get_joint_diagnostics", {"top_k": 5})
        assert jdiag["ok"] is True
        assert jdiag["top_k"] == 5
        assert len(jdiag["joints"]) == 1

        # 3. run_dr_robustness_sweep
        sweep = executor.execute(
            "run_dr_robustness_sweep",
            {"model_id": "robotera_l7", "mode": "polar_push", "duration_s": 1.2},
        )
        assert sweep["ok"] is True
        assert sweep["mode"] == "polar_push"
        assert sweep["survival_rate_pct"] == pytest.approx(83.3)

        # Invalid mode cleanly rejected
        bad_sweep = executor.execute("run_dr_robustness_sweep", {"mode": "invalid_mode"})
        assert bad_sweep["ok"] is False

        # 4. audit_mjcf_asset & audit_sim2sim_contract
        mjcf = executor.execute("audit_mjcf_asset", {"model_id_or_path": "robotera_l7"})
        assert mjcf["ok"] is True
        assert mjcf["verdict"] == "HEALTHY"

        contract = executor.execute("audit_sim2sim_contract", {"run_id": "l7_walk_v3"})
        assert contract["ok"] is True
        assert contract["aligned"] is True

        # 5. start_rl_training enriched dry_run
        dry = executor.execute(
            "start_rl_training",
            {
                "task": "shanshenbu",
                "gpu": "A100",
                "ref_npz": "rl_lab/assets/shanshenbu_ref.npz",
                "keep_session": False,
                "iterations": 80,
                "dry_run": True,
            },
        )
        assert dry["ok"] is True
        assert dry["payload"]["gpu"] == "A100"
        assert dry["payload"]["ref_npz"] == "rl_lab/assets/shanshenbu_ref.npz"
        assert dry["payload"]["keep_session"] is False

        # Reject path traversal in ref_npz
        bad_ref = executor.execute(
            "start_rl_training",
            {"task": "shanshenbu", "ref_npz": "../../etc/passwd", "dry_run": True},
        )
        assert bad_ref["ok"] is False

        # 6. compare_rl_runs (delegates to RLTrainingManager.compare_runs, and verify fallback too)
        cmp_res = executor.execute("compare_rl_runs", {"run_ids": ["l7_walk_v3", "l7_stand_v1"]})
        assert cmp_res["ok"] is True
        assert cmp_res["run_ids"] == ["l7_walk_v3", "l7_stand_v1"]
        assert len(cmp_res["runs"]) == 2
        assert "changed_weights" in cmp_res or "reward_config_diff" in cmp_res
        assert "best_run_id" in cmp_res or "recommended_run_id" in cmp_res

        fb_res = executor._compare_rl_runs_fallback(["l7_walk_v3", "l7_stand_v1"])
        assert fb_res["ok"] is True
        assert fb_res["source"] == "local_fallback"
        assert "reward_config_diff" in fb_res
        assert "best_run_id" in fb_res

        # 7. run_policy_stress_suite writes stress_test.json to BOTH policies/<id>/ and rl_lab/outputs/<id>/
        fake_outputs = tmp_path / "rl_outputs"
        (tmp_path / "policies" / "demo_pol").mkdir(parents=True)
        (fake_outputs / "demo_pol").mkdir(parents=True)

        class _FakePolicyRunner:
            look = None

            def run_stress_suite(self, policy_id: str | None = None) -> dict[str, Any]:
                return {
                    "ok": True,
                    "policy_id": policy_id,
                    "passed_count": 5,
                    "total_count": 5,
                    "readiness_score": 93.5,
                    "verdict": "READY",
                    "scenarios": [],
                    "bottlenecks": [],
                }

        monkeypatch.setattr(executor, "_get_policy_runner", lambda: _FakePolicyRunner())
        monkeypatch.setattr(executor, "_rl_outputs_dir", lambda: fake_outputs)
        stress = executor.execute("run_policy_stress_suite", {"policy_id": "demo_pol"})
        assert stress["ok"] is True
        assert stress["verdict"] == "READY"
        assert (tmp_path / "policies" / "demo_pol" / "stress_test.json").is_file()
        assert (fake_outputs / "demo_pol" / "stress_test.json").is_file()
        assert len(stress["stress_test_saved_paths"]) == 2

        # 8. check_trajectory_quality & export_lerobot_dataset (v2.1 & v3.0 + validation guards)
        tq = executor.execute("check_trajectory_quality", {"motion_id": "demo_motion"})
        assert tq["ok"] is True
        assert tq["motion_id"] == "demo_motion"
        assert tq["score"] == pytest.approx(92.5)
        assert tq["grade"] == "A"
        assert tq["passed"] is True
        assert isinstance(tq["metrics"], dict) and tq["metrics"]["num_frames"] == 30
        assert tq["issues"] == []

        bad_tq = executor.execute("check_trajectory_quality", {"motion_id": "../../etc/passwd"})
        assert bad_tq["ok"] is False

        exp_v21 = executor.execute(
            "export_lerobot_dataset",
            {"motion_id": "demo_motion", "format_version": "v2.1", "dataset_name": "demo_v21"},
        )
        assert exp_v21["ok"] is True
        assert exp_v21["format_version"] == "v2.1"
        assert Path(exp_v21["path"]).is_file()
        assert Path(exp_v21["path"]).parent == (tmp_path / "exports")

        exp_v30 = executor.execute(
            "export_lerobot_dataset",
            {"action_id": "squat", "duration_sec": 1.2, "fps": 20.0, "format_version": "v3.0"},
        )
        assert exp_v30["ok"] is True
        assert exp_v30["format_version"] == "v3.0"
        assert exp_v30["action_id"] == "squat"
        assert Path(exp_v30["path"]).is_file()

        bad_ver = executor.execute("export_lerobot_dataset", {"format_version": "v9.9"})
        assert bad_ver["ok"] is False
    finally:
        st.close()


# ----------------------------------------------------------------------
# 2. Multimodal MCP `image` Block Support
# ----------------------------------------------------------------------


def test_mcp_tools_call_emits_image_block_and_strips_base64_from_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "studio.sim.sweep", _make_fake_sweep_module())
    st = AppState(exports_dir=tmp_path)
    try:
        executor = ResearchAgentExecutor(st)
        resp = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "capture_sim_filmstrip",
                    "arguments": {"views": ["hero", "side"], "include_base64": True},
                },
            },
            executor,
        )
        assert resp is not None
        result = resp["result"]
        assert result["isError"] is False
        content = result["content"]
        assert len(content) == 2

        text_block, image_block = content[0], content[1]
        assert text_block["type"] == "text"
        assert "dGVzdC1qcGVnLWJ5dGVz" not in text_block["text"]
        parsed_text = json.loads(text_block["text"])
        assert "image_b64" not in parsed_text
        assert parsed_text["url"] == "/api/exports/filmstrip_test.jpg"

        assert image_block == {
            "type": "image",
            "data": "dGVzdC1qcGVnLWJ5dGVz",
            "mimeType": "image/jpeg",
        }
        assert "image_b64" not in result["structuredContent"]

        # Verify data-URI prefix stripping as well
        class _DataUriExecutor:
            def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
                return {
                    "ok": True,
                    "url": "/api/exports/x.png",
                    "image_b64": "data:image/png;base64,aGVsbG8=",
                }

        resp2 = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 100,
                "method": "tools/call",
                "params": {"name": "capture_sim_filmstrip", "arguments": {}},
            },
            _DataUriExecutor(),  # type: ignore[arg-type]
        )
        assert resp2 is not None
        assert resp2["result"]["content"][1] == {
            "type": "image",
            "data": "aGVsbG8=",
            "mimeType": "image/png",
        }
    finally:
        st.close()


# ----------------------------------------------------------------------
# 3. Offline Copilot Research Prompt Dispatch & Multi-Round Ceiling
# ----------------------------------------------------------------------


def test_offline_copilot_dispatches_real_research_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "studio.sim.sweep", _make_fake_sweep_module())
    monkeypatch.setitem(sys.modules, "studio.core.lerobot_export", _make_fake_lerobot_module())

    # Verify default max_rounds raised from 4 to 10
    sig = inspect.signature(NLController.stream_chat_with_tools)
    assert sig.parameters["max_rounds"].default == 10

    banned_jargon = ("门禁", "体检", "共驾", "阻断项", "补跑", "安全包络")

    st = AppState(
        motions_dir=tmp_path / "motions",
        exports_dir=tmp_path / "exports",
    )
    try:
        nl = st.ensure_nl()

        # 1a. check_sim2real_readiness (legacy alias input still triggers tool, output uses plain engineering Chinese)
        events_s2r = list(
            nl.stream_chat_with_tools(
                messages=[{"role": "user", "content": "对 l7_walk_v3 做 Sim2Real 就绪门禁体检"}],
                state=st,
                use_llm=False,
            )
        )
        tool_names = [e["name"] for e in events_s2r if e.get("type") == "tool_call"]
        rich_cards = [e for e in events_s2r if e.get("type") == "rich_card"]
        done_ev = next(e for e in events_s2r if e.get("type") == "done")
        assert "check_sim2real_readiness" in tool_names
        assert any(rc["card_type"] == "sim2real_readiness" and rc["tool"] == "check_sim2real_readiness" for rc in rich_cards)
        assert "l7_walk_v3" in done_ev["reply"]
        assert "我是离线模式下的 AI 仿真助手" not in done_ev["reply"]
        for term in banned_jargon:
            assert term not in done_ev["reply"]

        # 1b. check_sim2real_readiness (natural engineering phrase)
        events_s2r_nat = list(
            nl.stream_chat_with_tools(
                messages=[{"role": "user", "content": "对 l7_walk_v3 做部署检查"}],
                state=st,
                use_llm=False,
            )
        )
        assert any(e.get("type") == "tool_call" and e.get("name") == "check_sim2real_readiness" for e in events_s2r_nat)

        # 2. inspect_local_environment + list_compute_targets
        events_env = list(
            nl.stream_chat_with_tools(
                messages=[{"role": "user", "content": "检查本地环境与 GPU 算力"}],
                state=st,
                use_llm=False,
            )
        )
        env_tools = [e["name"] for e in events_env if e.get("type") == "tool_call"]
        env_done = next(e for e in events_env if e.get("type") == "done")
        assert "inspect_local_environment" in env_tools
        assert "list_compute_targets" in env_tools
        assert "我是离线模式下的 AI 仿真助手" not in env_done["reply"]

        # 3. propose_rl_experiment (must NOT collide with "抗推" push branch!)
        events_plan = list(
            nl.stream_chat_with_tools(
                messages=[{"role": "user", "content": "规划 L7 抗推走步 RL 实验"}],
                state=st,
                use_llm=False,
            )
        )
        plan_tools = [e["name"] for e in events_plan if e.get("type") == "tool_call"]
        plan_cards = [e for e in events_plan if e.get("type") == "rich_card"]
        plan_done = next(e for e in events_plan if e.get("type") == "done")
        assert "propose_rl_experiment" in plan_tools
        assert "apply_push_perturbation" not in plan_tools
        assert any(rc["card_type"] == "rl_experiment_plan" for rc in plan_cards)
        assert "我是离线模式下的 AI 仿真助手" not in plan_done["reply"]

        # 4. run_dr_robustness_sweep & audit_mjcf_asset offline dispatch (both legacy & natural phrases)
        events_dr = list(
            nl.stream_chat_with_tools(
                messages=[{"role": "user", "content": "帮我对 L7 跑一次 DR 鲁棒性扫描"}],
                state=st,
                use_llm=False,
            )
        )
        assert any(e.get("type") == "tool_call" and e.get("name") == "run_dr_robustness_sweep" for e in events_dr)
        assert any(e.get("type") == "rich_card" and e.get("card_type") == "dr_robustness_sweep" for e in events_dr)

        for mjcf_msg in ("给 robotera_l7 做一次 MJCF 模型体检", "给 robotera_l7 做一次模型检查"):
            events_mjcf = list(
                nl.stream_chat_with_tools(
                    messages=[{"role": "user", "content": mjcf_msg}],
                    state=st,
                    use_llm=False,
                )
            )
            mjcf_done = next(e for e in events_mjcf if e.get("type") == "done")
            assert any(e.get("type") == "tool_call" and e.get("name") == "audit_mjcf_asset" for e in events_mjcf)
            assert any(e.get("type") == "rich_card" and e.get("card_type") == "mjcf_audit" for e in events_mjcf)
            for term in banned_jargon:
                assert term not in mjcf_done["reply"]

        # 5. Offline dispatch for check_trajectory_quality & export_lerobot_dataset
        events_tq = list(
            nl.stream_chat_with_tools(
                messages=[{"role": "user", "content": "检查 demo_motion 的轨迹质量"}],
                state=st,
                use_llm=False,
            )
        )
        tq_done = next(e for e in events_tq if e.get("type") == "done")
        assert any(e.get("type") == "tool_call" and e.get("name") == "check_trajectory_quality" for e in events_tq)
        assert "92.5/100" in tq_done["reply"]
        assert "我是离线模式下的 AI 仿真助手" not in tq_done["reply"]

        events_ds = list(
            nl.stream_chat_with_tools(
                messages=[{"role": "user", "content": "把 demo_motion 导出为 LeRobot v3.0 数据集"}],
                state=st,
                use_llm=False,
            )
        )
        ds_calls = [e for e in events_ds if e.get("type") == "tool_call" and e.get("name") == "export_lerobot_dataset"]
        ds_done = next(e for e in events_ds if e.get("type") == "done")
        assert len(ds_calls) == 1
        assert ds_calls[0]["arguments"].get("format_version") == "v3.0"
        assert ds_calls[0]["arguments"].get("motion_id") == "demo_motion"
        assert "v3.0" in ds_done["reply"]
        assert "我是离线模式下的 AI 仿真助手" not in ds_done["reply"]

        # 6. Generic fallback help text also has zero awkward jargon
        events_help = list(
            nl.stream_chat_with_tools(
                messages=[{"role": "user", "content": "你好，请问你能做什么？"}],
                state=st,
                use_llm=False,
            )
        )
        help_done = next(e for e in events_help if e.get("type") == "done")
        assert "我是离线模式下的 AI 仿真助手" in help_done["reply"]
        for term in banned_jargon:
            assert term not in help_done["reply"]
    finally:
        st.close()


# ----------------------------------------------------------------------
# 4. CLI-Mode Rich Cards, state_sync, workspace_context & External Apps
# ----------------------------------------------------------------------


def test_cli_bridge_rich_cards_workspace_context_and_external_order(tmp_path: Path) -> None:
    # 1. External app order for global open-source developers
    integrations = CLI_AGENT_REGISTRY.get_external_integrations(studio_url="http://127.0.0.1:8765")
    app_ids = [a["id"] for a in integrations["external_apps"]]
    assert app_ids == [
        "agy_cli",
        "claude_code",
        "cursor_claude_desktop",
        "gemini_cli",
        "codex_cli",
        "orca_sharkode_magpie",
    ]

    # 2. ClaudeCodeCLIProvider rich_card & state_sync emission
    claude = ClaudeCodeCLIProvider()
    state: dict[str, Any] = {}

    # Sim2Real readiness -> tool_result + rich_card
    claude.parse_output_line(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_s2r",
                            "name": "mcp__mujolab__check_sim2real_readiness",
                            "input": {"run_id": "l7_walk_v1"},
                        }
                    ]
                },
            }
        ),
        state,
    )
    ev_s2r = claude.parse_output_line(
        json.dumps(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_s2r",
                            "is_error": False,
                            "content": [
                                {"type": "text", "text": json.dumps({"ok": True, "run_id": "l7_walk_v1", "score": 96.0, "grade": "A"})}
                            ],
                        }
                    ]
                },
            }
        ),
        state,
    )
    assert ev_s2r[0][0] == "tool_result"
    assert ("rich_card", {
        "card_type": "sim2real_readiness",
        "tool": "check_sim2real_readiness",
        "data": {"ok": True, "run_id": "l7_walk_v1", "score": 96.0, "grade": "A"},
    }) in ev_s2r

    # DR robustness sweep -> tool_result + rich_card
    claude.parse_output_line(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_dr",
                            "name": "mcp__mujolab__run_dr_robustness_sweep",
                            "input": {"mode": "grid"},
                        }
                    ]
                },
            }
        ),
        state,
    )
    ev_dr = claude.parse_output_line(
        json.dumps(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_dr",
                            "is_error": False,
                            "content": [
                                {"type": "text", "text": json.dumps({"ok": True, "mode": "grid", "survival_rate_pct": 88.0})}
                            ],
                        }
                    ]
                },
            }
        ),
        state,
    )
    assert any(
        ev == "rich_card" and payload["card_type"] == "dr_robustness_sweep" and payload["tool"] == "run_dr_robustness_sweep"
        for ev, payload in ev_dr
    )

    # Mutating sim tool -> emits state_sync
    claude.parse_output_line(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu_env",
                            "name": "mcp__mujolab__set_physics_environment",
                            "input": {"gravity_preset": "moon"},
                        }
                    ]
                },
            }
        ),
        state,
    )
    ev_env = claude.parse_output_line(
        json.dumps(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_env",
                            "is_error": False,
                            "content": [{"type": "text", "text": json.dumps({"ok": True, "gravity_z": -1.62})}],
                        }
                    ]
                },
            }
        ),
        state,
    )
    assert ("state_sync", {"tool": "set_physics_environment"}) in ev_env

    # Gemini CLI provider rich_card parity
    gem = GeminiCLIProvider()
    gstate: dict[str, Any] = {}
    gem.parse_output_line(
        json.dumps({"type": "tool_use", "tool_id": "g1", "tool_name": "check_sim2real_readiness", "parameters": {"run_id": "l7_walk_v1"}}),
        gstate,
    )
    gev = gem.parse_output_line(
        json.dumps({"type": "tool_result", "tool_id": "g1", "status": "ok", "output": json.dumps({"ok": True, "grade": "A"})}),
        gstate,
    )
    assert any(ev == "rich_card" and payload["card_type"] == "sim2real_readiness" for ev, payload in gev)

    # 3. workspace_context formatting into CLI prompt
    ws = {
        "tab": "rl_lab",
        "model_id": "robotera_l7",
        "policy_id": "l7_walk_v1",
        "run_id": "l7_walk_v1",
    }
    ctx_header = format_workspace_context(ws)
    assert len(ctx_header.splitlines()) == 2
    assert "当前页面: rl_lab" in ctx_header
    assert "当前模型: robotera_l7" in ctx_header
    assert "选中策略: l7_walk_v1" in ctx_header
    assert "最近实验: l7_walk_v1" in ctx_header

    prompt = _format_prompt_with_history("检查这个策略", None, workspace_context=ws)
    assert "当前页面: rl_lab" in prompt
    assert "当前用户请求：检查这个策略" in prompt

    # Verify CLIAgentRegistry.stream_chat forwards workspace_context into CLI subprocess prompt
    captured_prompts: list[str] = []

    class _CaptureProvider(CLIAgentProvider):
        id = "capture_ws"
        name = "Capture WS CLI"
        binary = "python3"
        description = "Test provider"

        def build_command(self, binary_path: str, prompt: str, *, mcp_config_path: Path, model: str | None = None) -> list[str]:
            captured_prompts.append(prompt)
            return [sys.executable, "-c", "print('OK')"]

    reg = CLIAgentRegistry()
    reg.register(_CaptureProvider())
    list(reg.stream_chat("capture_ws", "看看当前策略", workspace_context=ws))
    assert captured_prompts and "当前页面: rl_lab" in captured_prompts[0]
    assert "选中策略: l7_walk_v1" in captured_prompts[0]

    # 4. FastAPI routes accept workspace_context & experiment_result cleanly
    st = AppState(motions_dir=tmp_path / "m", exports_dir=tmp_path / "e", policies_dir=tmp_path / "p")
    app = create_app(state=st, motions_dir=tmp_path / "m")
    try:
        with TestClient(app) as client:
            r_learn = client.post(
                "/api/learn/coach/stream",
                json={
                    "module_id": "lab_pd_control",
                    "message": "帮我分析一下结果",
                    "use_llm": False,
                    "workspace_context": ws,
                    "experiment_result": {
                        "variant_a": {"label": "低 Kp"},
                        "variant_b": {"label": "临界阻尼"},
                        "metrics_a": {"max_tilt_deg": 18.5, "peak_torque_nm": 90.0, "survived": False},
                        "metrics_b": {"max_tilt_deg": 3.2, "peak_torque_nm": 64.0, "survived": True},
                        "winner_note": "临界阻尼更稳。",
                    },
                },
            )
            assert r_learn.status_code == 200
            assert "18.5" in r_learn.text
            assert "event: done" in r_learn.text

            r_nl = client.post(
                "/api/nl/chat/stream",
                json={
                    "message": "对 l7_walk_v3 做 Sim2Real 就绪门禁体检",
                    "use_llm": False,
                    "workspace_context": ws,
                },
            )
            assert r_nl.status_code == 200
            assert "event: rich_card" in r_nl.text
            assert "sim2real_readiness" in r_nl.text
    finally:
        st.close()


def test_real_sweep_and_mcp_multimodal_integration(tmp_path: Path) -> None:
    """End-to-end integration against the real ``studio.sim.sweep`` implementation."""
    st = AppState(exports_dir=tmp_path)
    try:
        ex = ResearchAgentExecutor(st)

        jdiag = ex.execute("get_joint_diagnostics", {"top_k": 5})
        assert jdiag["ok"] is True
        assert isinstance(jdiag.get("joints"), list)

        mjcf = ex.execute("audit_mjcf_asset", {"model_id_or_path": "robotera_l7"})
        assert mjcf["ok"] is True
        assert mjcf["grade"] in ("A", "B", "C", "F")

        contract = ex.execute("audit_sim2sim_contract", {"run_id": "l7_walk_v3"})
        assert contract["ok"] is True
        assert "checks" in contract

        mcp_resp = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 77,
                "method": "tools/call",
                "params": {
                    "name": "capture_sim_filmstrip",
                    "arguments": {"views": ["front"], "num_frames": 2, "duration_s": 0.2, "include_base64": True},
                },
            },
            ex,
        )
        assert mcp_resp is not None
        assert mcp_resp["result"]["isError"] is False
        content = mcp_resp["result"]["content"]
        assert len(content) == 2
        assert content[0]["type"] == "text"
        assert "image_b64" not in json.loads(content[0]["text"])
        assert content[1]["type"] == "image"
        assert content[1]["mimeType"] == "image/jpeg"
        assert len(content[1]["data"]) > 100

        # Real studio.core.lerobot_export integration through ResearchAgentExecutor & MCP
        live_exp = ex.execute(
            "export_lerobot_dataset",
            {"action_id": "squat", "duration_sec": 0.4, "fps": 15.0, "format_version": "v3.0", "dataset_name": "real_squat"},
        )
        assert live_exp["ok"] is True
        assert live_exp["format_version"] == "v3.0"
        assert Path(live_exp["path"]).is_file()
        assert Path(live_exp["path"]).parent == tmp_path
        assert "quality" in live_exp and live_exp["frames"] >= 2

        avail_motions = ex._get_studio().available_motions()
        if avail_motions:
            first_mid = str(avail_motions[0]["motion_id"])
            qual_resp = handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 78,
                    "method": "tools/call",
                    "params": {
                        "name": "check_trajectory_quality",
                        "arguments": {"motion_id": first_mid},
                    },
                },
                ex,
            )
            assert qual_resp is not None
            assert qual_resp["result"]["isError"] is False
            qual_body = json.loads(qual_resp["result"]["content"][0]["text"])
            assert qual_body["ok"] is True
            assert qual_body["motion_id"] == first_mid
            assert isinstance(qual_body["score"], (int, float))
            assert qual_body["grade"] in ("A", "B", "C", "D", "F")
            assert isinstance(qual_body["passed"], bool)
            assert isinstance(qual_body["metrics"], dict)
            assert isinstance(qual_body["issues"], list)
    finally:
        st.close()


def test_backend_user_facing_copy_has_no_jargon() -> None:
    """Verify zero awkward jargon appears in user-facing backend outputs & tool schemas."""
    banned = ("门禁", "体检", "共驾", "阻断项", "补跑", "安全包络")

    # 1. All 19 RESEARCH_TOOLS schemas
    tools_blob = json.dumps(RESEARCH_TOOLS, ensure_ascii=False)
    for term in banned:
        assert term not in tools_blob, f"Found banned term {term!r} in RESEARCH_TOOLS"

    # 2. CLI Agent Bridge descriptions & integration payloads
    cli_blob = json.dumps(
        {
            "providers": CLI_AGENT_REGISTRY.detect_all(),
            "integrations": CLI_AGENT_REGISTRY.get_external_integrations(studio_url="http://127.0.0.1:8800"),
        },
        ensure_ascii=False,
    )
    for term in banned:
        assert term not in cli_blob, f"Found banned term {term!r} in cli_bridge"

    # 3. Real Sim2Real readiness reports across ready/conditional, blocked, and incomplete policies
    for run_id in ("l7_walk_v3", "l7_athletic_jump_v1", "xbot_l_walk_v1"):
        rep = evaluate_sim2real_readiness(run_id)
        rep_blob = json.dumps(rep, ensure_ascii=False)
        for term in banned:
            assert term not in rep_blob, f"Found banned term {term!r} in sim2real readiness report for {run_id}"
